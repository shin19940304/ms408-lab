# External Primary-Source Benchmarks (`data/external/`)

This directory contains unmodified primary-source code, tables, plaintexts, and published outputs downloaded directly from the authors' official GitHub repositories for reproducible benchmarking in Route B v2 (`benchmark_route_b_v2.py`).

## 1. Naibbe Cipher (`data/external/naibbe/`)
- **Source**: https://github.com/greshko/naibbe-cipher
- **Citation**: Greshko, Michael A. (2025). "The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext." *Cryptologia*, 50(6), 573–609. https://doi.org/10.1080/01611194.2025.2566408
- **License**: Modified MIT License (see `data/external/naibbe/LICENSE`)
- **Files included**:
  - `naibbe.py`, `naibbe_v2.py`: Official Python implementations
  - `references/naibbe_tables.csv`: Official substitution tables
  - `encrypted/nathist_output_ciphertext.txt` (saved here as `nathist_output_ciphertext.txt`): Official published ciphertext of Pliny's *Naturalis Historia*
  - `nathist_book16.txt`: Pliny the Elder, *Naturalis Historia* Book 16 (Latin plaintext)
  - `divina_commedia.txt`: Dante Alighieri, *Divina Commedia* (14th-century Italian plaintext)

## 2. Self-Citation Text Generator (`data/external/timm_schinner/`)
- **Source**: https://github.com/TorstenTimm/SelfCitationTextgenerator
- **Citation**: Timm, Torsten, & Schinner, Andreas (2020). "A possible generating algorithm of the Voynich manuscript." *Cryptologia*, 44(1), 1–19. https://doi.org/10.1080/01611194.2019.1596999
- **License**: MIT License (see `data/external/timm_schinner/LICENSE`)
- **Files included**:
  - `generated_text.txt`: Official unmodified published sample output
  - `text-generator.jar`, `conf.properties`: Official generator executable and default configuration
