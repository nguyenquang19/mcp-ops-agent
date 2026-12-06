# Data Sources & Provenance

## Track B — Brazilian Consumer Law Corpus (`data/laws/*.jsonl`)

Each `.jsonl` file contains UTF-8 `LawChunk` records (1 article per chunk, valid at current text).

### Copyright / License
- Official Brazilian legislation is in the public domain / excluded from copyright protection under **Lei nº 9.610/1998, Art. 8º, IV** (*"Os textos de tratados ou convenções, leis, decretos, regulamentos, decisões judiciais e demais atos oficiais"*).

### Documents

#### `CDC` — Lei nº 8.078, de 11 de setembro de 1990 (Código de Defesa do Consumidor)
- **URL:** https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm
- **Fetched (UTC ISO-8601):** `2026-12-05T08:40:00.342309+00:00`
- **Output file:** `data/laws/cdc.jsonl`
- **Chunks kept:** 118 (skipped `(Vetado)`/`(Revogado)` articles: 12)
- **Raw HTML SHA-256:** `5944025f713347bb0e4d3a3f852121468dcbb25f4f21ec5c3aa92df25971ccd1`
- **JSONL SHA-256:** `fbedf22482513ff9eef8491b1291196b4ac1cb685864ee49e4ce9f742d1634ce`
- **Limitation note:** The compiled Planalto page (`l8078compilado.htm`) includes amendments enacted after 2018 (e.g., Art. 54-A–54-G and Art. 104-A–104-C added by Lei nº 14.181/2021).

#### `D7962` — Decreto nº 7.962, de 15 de março de 2013 (comércio eletrônico)
- **URL:** https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2013/decreto/d7962.htm
- **Fetched (UTC ISO-8601):** `2026-12-05T08:40:01.968172+00:00`
- **Output file:** `data/laws/d7962.jsonl`
- **Chunks kept:** 9 (skipped `(Vetado)`/`(Revogado)` articles: 0)
- **Raw HTML SHA-256:** `558d3c8bf4bc8ba9790d095336ae1a61411baff6d1473b7aae8280d1644e5a54`
- **JSONL SHA-256:** `63b6ff45997cfd0d0a3820050bcb4c96f3a9639b42859e0addb791a6866017c4`

#### `D6523` — Decreto nº 6.523, de 31 de julho de 2008 (SAC)
- **URL:** https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2008/decreto/d6523.htm
- **Fetched (UTC ISO-8601):** `2026-12-05T08:40:04.065271+00:00`
- **Output file:** `data/laws/d6523.jsonl`
- **Chunks kept:** 22 (skipped `(Vetado)`/`(Revogado)` articles: 0)
- **Raw HTML SHA-256:** `0245e48f258b3cf43493986adca0bcfa1ce09f4ec3a3828f5af2a4b2d4173048`
- **JSONL SHA-256:** `01a6a8e6c823ae991403ed87fe1d2df8170462b3f24f781dbeea8320fa747031`
- **Validity note:** Decreto nº 6.523/2008 was revoked/replaced by **Decreto nº 11.034/2022**. It is retained because Track B Olist data covers 2016–2018 (`AS_OF_DATE = 2018-10-17 17:30:18`), when Decreto nº 6.523/2008 was in force.

## Track B — Olist Brazilian E-Commerce Dataset (`data/ops.db`)

- **Kaggle slug:** `olistbr/brazilian-ecommerce`
- **License:** CC BY-NC-SA 4.0
- **Expected `AS_OF_DATE`:** `2018-10-17 17:30:18` (`max(orders.order_purchase_timestamp)`)
- **Built (UTC ISO-8601):** `2026-12-05T10:18:43Z`
- **Row counts:** `orders`: 99,441 · `order_items`: 112,650 · `order_payments`: 103,886 · `order_reviews`: 99,224 · `customers`: 99,441 · `sellers`: 3,095 · `products`: 32,951 · `category_translation`: 71
- **`ops.db` SHA-256:** `4c5bf974f7bb888204d02201fa5d76be505fbeb2c1e55f35af8de4deb8ea8396`

## Track A — `tau2-bench` Retail Domain (`data/raw/tau2-bench/`, gitignored)

- **Repository:** `https://github.com/sierra-research/tau2-bench`
- **Pinned commit SHA:** `65e418bb7cea9cbf546811ac9ec96e7f4468e6c4`
- **License:** MIT License (Copyright © 2025 Sierra Research)
- **Fetched (UTC ISO-8601):** `2026-12-06T03:23:21Z`
- **Retail tasks (`split_tasks.json`):** `base` = 114 (`train` = 74, `test` = 40)
- **Storage note:** Raw benchmark data is gitignored under `data/raw/tau2-bench/` and never committed to this repo; fetch reproducibly with `uv run python -m data.fetch_tau2`.
