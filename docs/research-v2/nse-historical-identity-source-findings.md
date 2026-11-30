# NSE historical identity-source findings

**Scope:** V2 research branch only. Findings from live GitHub Actions probes on 30 November 2026.  
**Disposition:** Source discovery is partially successful; full historical identity evidence remains blocked.

## 1. Official source facts

- NSE Circular NSE/MSD/60315 dated 19 January 2024 says daily CM MII security files are additionally disseminated on the NSE website and that this website dissemination is effective from **5 February 2024**. The file naming convention is `NSE_CM_security_ddmmyyyy.csv.gz`.
- NSE's historical capital-market data note describes a monthly Masters snapshot as of the end of the preceding month. It specifies ISIN, symbol, series, name and deleted flag, with the example path `199903/Masters/1999/Mar/19990228.gz`.
- The NSE master-data specification defines LONG date/time values as seconds from midnight 1 January 1980. The MII parser uses this epoch for listing, removal and readmission dates.

## 2. Live capture results

### Daily MII security master

Automated HTTPS capture succeeded for all four samples:

| Snapshot date | Raw bytes | Parsed rows | Invalid placeholder ISIN rows |
|---|---:|---:|---:|
| 2024-02-05 | 829,818 | 24,751 | 259 |
| 2024-02-06 | 830,497 | 24,776 | 261 |
| 2025-09-30 | 1,072,777 | 32,534 | 341 |
| 2026-11-27 | 1,280,506 | 38,591 | 444 |

The parser recognizes the observed CSV field names, including `TckrSymb`, `SctySrs`, `ISIN`, `ListgDt`, `RmvlDt` and `RadmssnDt`. It preserves placeholder identifiers and flags them; it does not silently convert them into valid ISINs. All four samples had zero missing ISIN fields.

### Daily bhavcopy identity observations

Both the legacy NSE CSV-ZIP format and the UDiFF CSV-ZIP format were captured and parsed:

| Date | Format | Identity rows | Unique symbols | Invalid / missing ISIN rows |
|---|---|---:|---:|---:|
| 2018-03-28 | Legacy | 1,872 | 1,770 | 0 / 0 |
| 2020-03-31 | Legacy | 1,952 | 1,800 | 0 / 0 |
| 2024-07-05 | Legacy | 2,775 | 2,772 | 0 / 0 |
| 2024-07-08 | UDiFF | 2,815 | 2,808 | 0 / 0 |
| 2026-11-27 | UDiFF | 3,756 | 3,752 | 0 / 0 |

The 8 July 2024 UDiFF format transition is handled separately from the legacy file format. Each parsed record is a date-specific observation with source URL, raw-document SHA-256 and retrieval timestamp. It is **not** automatically converted into a continuous effective-date interval.

### Monthly historical Masters route

The relative directory structure documented by NSE was tested against four candidate public roots for effective months March 1999, March 2020 and February 2024. All candidate requests returned HTTP 404. The public route is therefore unresolved. The monthly Masters documentation is not treated as proof that the raw snapshots have been acquired.

## 3. Important limitations

1. These are representative date probes, not a complete historical backfill.
2. Daily bhavcopy confirms identity observations for securities present in that day's file. It does not by itself prove the complete listed universe, non-traded securities, listing/delisting intervals or index membership.
3. The MII file contains placeholder/test instruments with non-ISIN identifiers. Those are preserved as review rows and must be excluded from verified-identity outputs unless independently resolved.
4. The raw captures are retained as GitHub Actions artifacts for this discovery run. They are not yet a durable, versioned quarterly research archive.
5. Historical monthly Masters snapshots before the public MII dissemination start remain unresolved.

## 4. Next implementation steps

1. Derive an exchange-session date list and run a quarter-scoped bhavcopy backfill from 2018 onward.
2. Persist raw source files, normalized date-specific identity observations and a per-file hash manifest in year/quarter partitions.
3. Reconcile the daily identity observations against the existing 501-symbol universe and historical listing cases without auto-joining different ISINs.
4. Build effective-date intervals only where a sequence of source observations and independent event evidence supports the boundaries.
5. Keep any date with missing or conflicting identity evidence in REVIEW / ineligible status.
6. Complete corporate-action and point-in-time index membership evidence before allowing historical performance claims.

**Promotion status remains blocked.** This source work does not authorize model training promotion, V2 production use or any change to V1.
