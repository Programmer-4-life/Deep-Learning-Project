# Data Inspection Report - PSX OHLCV & NCCPL UIN-wise Settlement

Files: `psx_historical_data_clean.csv`, `NCCPL_UIN_Settlement.csv`. Fundamental data: not provided / excluded.

## PSX OHLCV: structure

- shape: 393,576 rows x 10 columns
- columns: ['SYMBOL', 'LDCP', 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'CHANGE', 'CHANGE (%)', 'VOLUME', 'Date']
- dtypes as read by pandas (sample-inferred; object = text/mixed):
```
              dtype
SYMBOL       object
LDCP        float64
OPEN        float64
HIGH        float64
LOW         float64
CLOSE       float64
CHANGE      float64
CHANGE (%)   object
VOLUME        int64
Date         object
```

## PSX OHLCV: dates and symbols

- date range: 2022-06-01 -> 2026-11-06
- unique dates: 987; unparseable/missing dates: 0
- unique symbols: 796
- rows per date: min 1, median 437, max 654

## PSX OHLCV: missing / placeholder values

```
            empty_NaN  non_numeric_tokens
CHANGE              0                  52
CHANGE (%)          0                  52
CLOSE               0                  52
Date                0                   0
HIGH                0                  52
LDCP                0                  52
LOW                 0                  52
OPEN                0                  52
SYMBOL              0                   0
VOLUME              0                  52
```
  - LDCP: tokens {'No data available in table': 52}
  - OPEN: tokens {'No data available in table': 52}
  - HIGH: tokens {'No data available in table': 52}
  - LOW: tokens {'No data available in table': 52}
  - CLOSE: tokens {'No data available in table': 52}
  - CHANGE: tokens {'No data available in table': 52}
  - CHANGE (%): tokens {'No data available in table': 52}
  - VOLUME: tokens {'No data available in table': 52}

## PSX OHLCV: duplicates

- exact duplicate rows: 0
- duplicate (date, symbol) keys: 0 (of which with CONFLICTING values: 0)

## PSX OHLCV: symbol consistency

- with leading/trailing whitespace: 0 []
- not upper-case: 1 ['No data available in table']
- containing non-alphanumeric chars: 1 ['No data available in table']
- debt/govt-security/sukuk-like codes (TFC, SC, P01GIS..., PK12TB..., KFGB): 119 e.g. ['EPCLSC', 'HUBCSC2', 'PK03TB280722', 'JSTFC11', 'HUBPHLSC', 'AKBLTFC7', 'AGSILSC', 'JSBLTFC1']
- rights-letter-like codes (TICKER + R + digit): 20 e.g. ['OBOYR1', 'BAPLR1', 'ASCR2', 'MODAMR1', 'JSBLR1', 'SEARLR2', 'TREETR2', 'TCORPR1']
- placeholder rows (SYMBOL='No data available in table'): 52 on 52 dates

## PSX OHLCV: invalid values and outliers (placeholder rows excluded)

```
                                        rows
HIGH < LOW                                 0
OPEN outside [LOW, HIGH]                1068
CLOSE outside [LOW, HIGH]              16205
any price <= 0                          7472
VOLUME == 0                             4731
VOLUME < 0                                 0
CHANGE != CLOSE - LDCP (|diff|>0.011)      0
```
- CHANGE (%) quantiles:
```
       CHANGE (%)
0.000     -100.00
0.001     -100.00
0.010      -10.00
0.500        0.00
0.990       10.06
0.999       23.31
1.000    10000.00
```
- rows with OPEN=HIGH=LOW=0 (no trade that day; CLOSE carried from LDCP): 6,503 (of which VOLUME==0: 4,725)
- rows with CLOSE == 0 (matured/delisted instruments, -100% change): 1,537
- CLOSE outside [LOW, HIGH] with OHLC all > 0 and VOLUME > 0: 11,228 (PSX CLOSE is a closing-session price; on thinly traded stocks it can stay at LDCP)
- 'clean traded' rows (all prices > 0, VOLUME > 0, LOW<=CLOSE<=HIGH): 374,824
- |CHANGE (%)| > 10 (beyond usual PSX circuit band, could be corporate action/ex-date/new listing): 9,267 rows
- |CHANGE (%)| > 30: 1,807 rows
- VOLUME quantiles:
```
             VOLUME
0.000  0.000000e+00
0.010  0.000000e+00
0.250  3.453000e+03
0.500  4.021700e+04
0.750  4.800000e+05
0.990  2.567982e+07
0.999  3.735050e+08
1.000  3.600000e+10
```
- LDCP == previous observed CLOSE for 72.5% of rows with a previous row (mismatches reflect missing days, non-trading days for that stock, or price adjustments)
- observations per symbol: min 1, median 575, max 936; symbols with >=500 rows: 431

## NCCPL UIN settlement: structure

- shape: 471,098 rows x 9 columns
- columns: ['Date', 'Symbol', 'Name', 'Trade Volume', 'Trade Value', 'UIN Settlement Volume', 'UIN Settlement Value', 'UIN Percentage Volume', 'UIN Percentage Value']
- dtypes as read by pandas (sample-inferred; object = text/mixed):
```
                        dtype
Date                   object
Symbol                 object
Name                   object
Trade Volume           object
Trade Value            object
UIN Settlement Volume  object
UIN Settlement Value   object
UIN Percentage Volume  object
UIN Percentage Value   object
```

## NCCPL UIN settlement: dates and symbols

- date range: 2022-06-01 -> 2026-11-06
- unique dates: 1,100; unparseable/missing dates: 1
- unique symbols: 764
- rows per date: min 303, median 448, max 904

## NCCPL UIN settlement: missing / placeholder values

```
                       empty_NaN  non_numeric_tokens
Date                           1                   0
Name                           0                   0
Symbol                         0                   0
Trade Value                    0                   0
Trade Volume                   0                   0
UIN Percentage Value           0                 341
UIN Percentage Volume          0                 692
UIN Settlement Value           0                 331
UIN Settlement Volume          0                 680
```
  - UIN Settlement Volume: tokens {'-': 680}
  - UIN Settlement Value: tokens {'-': 331}
  - UIN Percentage Volume: tokens {'-': 692}
  - UIN Percentage Value: tokens {'-': 341}

## NCCPL UIN settlement: duplicates

- exact duplicate rows: 1,578
- duplicate (date, symbol) keys: 1,578 (of which with CONFLICTING values: 0)

## NCCPL UIN settlement: symbol consistency

- with leading/trailing whitespace: 0 []
- not upper-case: 0 []
- containing non-alphanumeric chars: 0 []
- debt/govt-security/sukuk-like codes (TFC, SC, P01GIS..., PK12TB..., KFGB): 148 e.g. ['SBLTFC', 'UBLTFC5', 'BAFLTFC6', 'JSBLTFC1', 'HUBCSC2', 'JSBLTFC2', 'JSTFC11', 'HUBPHLSC']
- rights-letter-like codes (TICKER + R + digit): 20 e.g. ['OBOYR1', 'ASCR2', 'MODAMR1', 'JSBLR1', 'SEARLR2', 'TREETR2', 'TCORPR1', 'IMAGER2']

## NCCPL UIN settlement: invalid values and outliers (exact duplicates and undated row excluded)

```
                                                    rows
UIN % Volume < 0 or > 100                              0
UIN % Value < 0 or > 100                               0
Settlement Volume > Trade Volume                       0
Trade Volume == 0                                      0
UIN % Volume != 100*SettVol/TradeVol (|diff|>0.01)     0
'-' in UIN % Volume                                  691
'-' in UIN % Value                                   340
```
- UIN Percentage Volume / Value distribution:
```
       UIN Percentage Volume_num  UIN Percentage Value_num
count                  468828.00                 469179.00
mean                       81.22                     81.42
std                        19.29                     19.10
min                         0.01                      0.01
25%                        68.64                     69.03
50%                        86.58                     86.66
75%                        99.35                     99.35
max                       100.00                    100.00
```
- share of rows exactly 100%: volume 20.9%, value 20.9%
- correlation(UIN % Volume, UIN % Value): 0.999
- rows with '-' UIN % Volume: Trade Volume describe -> {'min': 1.0, '50%': 500.0, 'max': 17352036.0}

## Join-key analysis: PSX (Date, SYMBOL) <-> NCCPL (Date, Symbol)

- dates: PSX 936, NCCPL 1100, common 928
- dates in NCCPL but missing from PSX: 172 (first: ['2023-02-08', '2023-03-02', '2023-03-30', '2023-04-03', '2023-04-17', '2023-04-28', '2023-05-02', '2023-05-08'])
- dates in PSX but missing from NCCPL: 8 ['2023-06-28', '2023-07-28', '2023-08-14', '2023-11-09', '2024-04-05', '2024-04-10', '2025-03-28', '2025-08-14']
```
      nccpl_dates  psx_dates
2022          147        147
2023          246        212
2024          246        191
2025          250        200
2026          211        186
```
- symbols: PSX 795, NCCPL 764, common 654
- PSX-only symbols: 141 e.g. ['AAL', 'AASM', 'ABSON', 'AMSL', 'ANLPS', 'ANNT', 'APOT', 'AZMT', 'BIIC', 'CHWC', 'DBSL', 'DCTL', 'DKTM', 'DSFL', 'ENGL']
- NCCPL-only symbols: 110 e.g. ['AKBLTFC6', 'BAFLTFC6', 'BAFLTFC8', 'BAFLTFC9', 'BAHLTFC10', 'BAHLTFC9', 'BIPLSC', 'BIPLSC2', 'BOPTFC2', 'FABLSC', 'HBLTFC2', 'JSBLTFC2', 'JSBLTFC3', 'JSBLTFC4', 'KELSC5']
- PSX rows matched to NCCPL on (date, symbol): 95.8% (377,038 / 393,524)
- NCCPL 'Trade Volume' / PSX 'VOLUME' on matched rows (1.0 = same quantity):
```
      ratio
0.01  0.029
0.05  0.726
0.25  1.000
0.50  1.000
0.75  1.009
0.95  1.652
0.99  7.403
```
- share of matched rows where ratio within 1%: 69.1%
- NCCPL rows (on PSX dates) with no PSX row: 17,036

## PSX date integrity (cross-checked against NCCPL Trade Volume)

- same-date agreement (share of PSX volumes == NCCPL trade volume): median 0.60, IQR 0.47-0.77
- PSX dates whose best-matching NCCPL date is a PREVIOUS day (stale page saved under a new date): 60
- PSX dates with same-date agreement < 20% -> UNVERIFIED, excluded downstream: 65 of 936
- first unverified dates: ['2022-11-16', '2022-12-29', '2023-01-03', '2023-01-17', '2023-01-18', '2023-01-23', '2023-01-25', '2023-01-27', '2023-02-09', '2023-02-28', '2023-03-03', '2023-03-07']
- per-date table saved to data/processed/psx_date_integrity.csv
